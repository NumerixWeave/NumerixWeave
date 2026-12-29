"""Model-aware TiPF authoring expressed through generic Studio widgets."""

from __future__ import annotations

from typing import Any

from nw_capabilities.contracts import (
    ActionRef,
    AuthoringBlock,
    AuthoringField,
    AuthoringPage,
    AuthoringProfile,
    AuthoringQuestion,
    AuthoringView,
    Comparison,
    CompletionHint,
    CoreCapability,
    ExposureLevel,
    FallbackPolicy,
    SemanticVersion,
    WidgetRef,
)
from nw_capabilities.experimental import hide_experimental_fields
from tipf.Models.registry import isothermal_names

from .documents import APP_ID, schema_bundle
from .guided_setup import QUESTIONS, QUESTIONS_UNMATCHED
from .operations import MICROSTRUCTURE_INSPECT_OPERATION_ID

_V1 = SemanticVersion(major=1, minor=0, patch=0)


def _widget(name: str, **metadata: Any) -> WidgetRef:
    """Reference one optional generic widget with provider-owned data."""
    return WidgetRef.model_validate(
        {
            "name": name,
            "major": 1,
            "fallback": FallbackPolicy.OPTIONAL,
            **metadata,
        }
    )


def _field(
    pointer: str,
    label: str,
    *,
    description: str = "",
    catalog_id: str = "",
    widget: WidgetRef | None = None,
    exposure: ExposureLevel = ExposureLevel.COMMON,
    visible_when: Comparison | None = None,
    **metadata: Any,
) -> AuthoringField:
    return AuthoringField(
        pointer=pointer,
        label=label,
        description=description,
        catalog_id=catalog_id,
        widget=widget,
        exposure=exposure,
        visible_when=visible_when,
        **metadata,
    )


def _page(
    page_id: str,
    title: str,
    description: str,
    *blocks: AuthoringBlock,
    actions: tuple[ActionRef, ...] = (),
    questions: tuple[AuthoringQuestion, ...] = (),
    questions_unmatched: str = "",
) -> AuthoringPage:
    return AuthoringPage(
        id=page_id,
        title=title,
        description=description,
        blocks=blocks,
        actions=actions,
        questions=questions,
        questions_unmatched=questions_unmatched,
    )


def _guided_pages() -> tuple[AuthoringPage, ...]:
    isothermal_model = Comparison(
        op="in",
        pointer="/physics/model",
        value=isothermal_names(),
    )
    return (
        _page(
            "tipf-grid-domain",
            "Grid / Domain",
            "Size of the domain, voxel spacing and width of the interface.",
            AuthoringBlock(
                id="tipf-grid-domain-fields",
                title="Case and grid",
                fields=(
                    _field("/name", "Simulation name", exposure=ExposureLevel.ESSENTIAL),
                    _field("/grid/dims", "Number of dimensions", exposure=ExposureLevel.ESSENTIAL),
                    _field(
                        "/grid/physical_domain",
                        "Domain size",
                        widget=_widget(
                            "vector",
                            componentCountPointer="/grid/dims",
                            componentLabelsByCount={"2": ["x", "y"], "3": ["x", "y", "z"]},
                        ),
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                    _field("/grid/space_step", "Voxel spacing"),
                    _field("/grid/stencil_scheme", "Stencil width"),
                    _field("/grid/n_cells_interface", "Cells across the interface"),
                ),
                completion=(
                    CompletionHint(pointer="/grid/dims", message="Choose a 2D or 3D domain."),
                    CompletionHint(
                        pointer="/grid/physical_domain",
                        message="Supply one positive extent per active dimension.",
                    ),
                ),
            ),
        ),
        _page(
            "tipf-model",
            "Model",
            "The model decides how many phases and species there are and which fields need "
            "boundary conditions.",
            AuthoringBlock(
                id="tipf-model-fields",
                title="Phase-field model",
                fields=(
                    _field(
                        "/physics/model",
                        "Phase-field model",
                        catalog_id="tipf.models",
                        description=(
                            "Sets the number of phases and species and the fields that need "
                            "boundary conditions."
                        ),
                        evaluateOnChange=True,
                        requirementProperties=[
                            "n_phases",
                            "n_species",
                            "supports_anisotropy",
                            "boundary_fields",
                        ],
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                    _field("/physics/anisotropy/kind", "Anisotropy type"),
                    _field(
                        "/physics/mechanical_coupling",
                        "Mechanical coupling",
                        widget=_widget("field-group", collapsed=True),
                        exposure=ExposureLevel.ADVANCED,
                    ),
                ),
                completion=(CompletionHint(pointer="/physics/model", message="Select a model."),),
            ),
            questions=QUESTIONS,
            questions_unmatched=QUESTIONS_UNMATCHED,
        ),
        _page(
            "tipf-materials-species",
            "Materials / Species",
            "Material constants, and the data of every phase pair and of every species in each "
            "phase.",
            AuthoringBlock(
                id="tipf-material-arity",
                title="Phases, species and material constants",
                fields=(
                    _field(
                        "/materials/n_phases",
                        "Number of phases",
                        description="Follows from the selected model.",
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                    _field(
                        "/materials/n_species",
                        "Number of species",
                        description="Follows from the selected model.",
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                    _field("/materials/gas_constant", "Gas constant R"),
                    _field("/materials/molar_volume", "Molar volume Vm"),
                    _field("/materials/solvent_melting_temp", "Solvent melting temperature"),
                ),
            ),
            AuthoringBlock(
                id="tipf-indexed-materials",
                title="Phase pairs and species",
                fields=(
                    _field(
                        "/materials/interactions",
                        "Phase interactions",
                        widget=_widget(
                            "key-value-table",
                            keyMode="indexed",
                            axes=[
                                {
                                    "label": "Phase i",
                                    "countPointer": "/materials/n_phases",
                                    "origin": 1,
                                },
                                {
                                    "label": "Phase j",
                                    "countPointer": "/materials/n_phases",
                                    "origin": 1,
                                },
                            ],
                            combination="unordered-distinct-pairs",
                            keyFormat="{0}{1}",
                            preserveUnknownKeys=True,
                            valueWidget="field-group@1",
                        ),
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                    _field(
                        "/materials/phase_species",
                        "Phase and species coefficients",
                        widget=_widget(
                            "key-value-table",
                            keyMode="indexed",
                            axes=[
                                {
                                    "label": "Phase",
                                    "countPointer": "/materials/n_phases",
                                    "origin": 1,
                                },
                                {
                                    "label": "Species",
                                    "countPointer": "/materials/n_species",
                                    "origin": 1,
                                },
                            ],
                            combination="cartesian-product",
                            keyFormat="{0}_{1}",
                            preserveUnknownKeys=True,
                            valueWidget="field-group@1",
                        ),
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                ),
            ),
        ),
        _page(
            "tipf-boundary-conditions",
            "Boundary Conditions",
            "One condition for every field of the model on every face of the domain.",
            AuthoringBlock(
                id="tipf-boundary-fields",
                title="Conditions on the faces",
                fields=(
                    _field(
                        "/bc/fields",
                        "Boundary conditions by field",
                        catalog_id="tipf.boundary-fields",
                        description=(
                            "The selected model decides which fields need conditions and how many "
                            "values each one takes."
                        ),
                        widget=_widget(
                            "face-policy",
                            modelPointer="/physics/model",
                            modelCatalogId="tipf.models",
                            modelFieldProperty="boundary_fields",
                            dimensionPointer="/grid/dims",
                            faceCatalogsByDimension={
                                "2": "tipf.faces.2d",
                                "3": "tipf.faces.3d",
                            },
                            policyCatalogId="tipf.boundary-kinds",
                            policyKindProperty="kind",
                            componentValueProperty="value",
                            preserveUnknownFields=True,
                            preserveInactiveFaces=True,
                            evaluateOnChange=True,
                        ),
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                ),
                completion=(
                    CompletionHint(
                        pointer="/bc/fields",
                        message="Set a condition for every field of the model on every face.",
                    ),
                ),
            ),
        ),
        _page(
            "tipf-initial-state",
            "Initial State",
            "Select the model's named initial condition; isothermal models also take a temperature.",
            AuthoringBlock(
                id="tipf-initial-state-fields",
                title="Model initial state",
                fields=(
                    _field(
                        "/physics/initial_condition",
                        "Initial condition",
                        catalog_id="tipf.initial-conditions",
                        description=(
                            "The choices depend on the model (KKS: CASE_1..CASE_9; "
                            "Binary Allen-Cahn: tanh_front). Leave empty for the model default."
                        ),
                        evaluateOnChange=True,
                        modelPointer="/physics/model",
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                    _field(
                        "/physics/temperature",
                        "Temperature [K]",
                        description=(
                            "Uniform, constant temperature of the KKS model; default 900 K. Models "
                            "without a temperature refuse it."
                        ),
                        visible_when=isothermal_model,
                    ),
                ),
                completion=(
                    CompletionHint(
                        pointer="/physics/initial_condition",
                        message="Pick a named initial condition or keep the model default.",
                    ),
                ),
            ),
        ),
        _page(
            "tipf-time-solver",
            "Time / Solver",
            "Time step, number of steps and the method of time integration.",
            AuthoringBlock(
                id="tipf-time-solver-fields",
                title="Time integration",
                fields=(
                    _field(
                        "/time",
                        "Time stepping",
                        widget=_widget("field-group"),
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                    _field(
                        "/solver",
                        "Solver",
                        widget=_widget("field-group"),
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                ),
            ),
        ),
        _page(
            "tipf-output",
            "Output",
            "Files written during the run and at its end, and the floating-point precision.",
            AuthoringBlock(
                id="tipf-output-fields",
                title="Output and precision settings",
                fields=(
                    _field(
                        "/output",
                        "Output",
                        widget=_widget("field-group"),
                        exposure=ExposureLevel.ESSENTIAL,
                    ),
                    _field(
                        "/optimization",
                        "Precision and device",
                        widget=_widget("field-group", collapsed=True),
                        exposure=ExposureLevel.ADVANCED,
                    ),
                ),
            ),
            actions=(
                ActionRef(action_id="validate", title="Validate"),
                ActionRef(action_id="save", title="Save"),
                ActionRef(
                    action_id="inspect-handoff",
                    title="Inspect a final state file",
                    operation_id=MICROSTRUCTURE_INSPECT_OPERATION_ID,
                    requires_capability=CoreCapability.OPERATION_INVOKE,
                ),
            ),
        ),
    )


def _complete_view() -> AuthoringView:
    return AuthoringView(
        id="tipf-complete",
        title="Complete case",
        description="The sections of the case, each with all its options.",
        pages=(
            AuthoringPage(
                id="tipf-complete-document",
                title="Complete case",
                blocks=(
                    AuthoringBlock(
                        id="tipf-complete-fields",
                        title="Sections of the case",
                        fields=tuple(
                            _field(pointer, label, exposure=ExposureLevel.EXPERT)
                            for pointer, label in (
                                ("/version", "Case format version"),
                                ("/name", "Simulation name"),
                                ("/grid", "Grid"),
                                ("/physics", "Model and initial state"),
                                ("/materials", "Materials"),
                                ("/bc", "Boundary conditions"),
                                ("/time", "Time stepping"),
                                ("/solver", "Solver"),
                                ("/output", "Output"),
                                ("/optimization", "Precision and device"),
                            )
                        ),
                    ),
                ),
            ),
        ),
    )


def build_authoring_profile() -> AuthoringProfile:
    """Build the bounded guided flow plus the complete schema fallback.

    Fields the schema marks experimental are left out of the guided flow; the complete
    view still edits them.
    """
    bundle = schema_bundle()
    return AuthoringProfile(
        app_id=APP_ID,
        profile_version=_V1,
        document_schema=bundle.ref,
        widget_vocabulary_version=_V1,
        views=(
            hide_experimental_fields(
                AuthoringView(
                    id="tipf-guided",
                    title="Phase-field case step by step",
                    description=(
                        "Domain, model, materials, boundary conditions, initial state, time "
                        "integration and output."
                    ),
                    pages=_guided_pages(),
                ),
                bundle.root,
            ),
            _complete_view(),
        ),
    )


__all__ = ["build_authoring_profile"]
