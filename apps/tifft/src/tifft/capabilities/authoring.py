"""TiFFT guided-authoring profile over the neutral capability contracts.

``build_authoring_profile`` emits only document pointers and generic widgets;
TiFFT meaning (phase ids, voxel files, FFT schemes) stays in catalogs and operations.
"""

from __future__ import annotations

from typing import Any

from nw_capabilities.contracts import (
    AuthoringBlock,
    AuthoringField,
    AuthoringPage,
    AuthoringProfile,
    AuthoringQuestion,
    AuthoringView,
    CompletionHint,
    ExposureLevel,
    FallbackPolicy,
    SemanticVersion,
    WidgetRef,
)
from nw_capabilities.experimental import hide_experimental_fields

from .documents import APP_ID, schema_bundle
from .field_titles import FIELD_TITLES
from .guided_setup import QUESTIONS, QUESTIONS_UNMATCHED
from .operations import VOXEL_INSPECT_OPERATION_ID

_V1 = SemanticVersion(major=1, minor=0, patch=0)


def _widget(name: str, **extras: Any) -> WidgetRef:
    """Build an optional reference to one Studio-owned built-in widget."""
    return WidgetRef.model_validate(
        {
            "name": name,
            "major": 1,
            "fallback": FallbackPolicy.OPTIONAL,
            **extras,
        }
    )


def _field(
    pointer: str,
    label: str,
    *,
    description: str = "",
    exposure: ExposureLevel = ExposureLevel.COMMON,
    widget: WidgetRef | None = None,
    catalog_id: str = "",
    **extra: Any,
) -> AuthoringField:
    return AuthoringField(
        pointer=pointer,
        label=label,
        description=description,
        exposure=exposure,
        widget=widget,
        catalog_id=catalog_id,
        **extra,
    )


def _page(
    page_id: str,
    title: str,
    description: str,
    fields: tuple[AuthoringField, ...],
    *,
    completion: tuple[CompletionHint, ...] = (),
    questions: tuple[AuthoringQuestion, ...] = (),
    questions_unmatched: str = "",
) -> AuthoringPage:
    return AuthoringPage(
        id=page_id,
        title=title,
        description=description,
        blocks=(
            AuthoringBlock(
                id=f"{page_id}-fields",
                title=title,
                fields=fields,
                completion=completion,
            ),
        ),
        questions=questions,
        questions_unmatched=questions_unmatched,
    )


def _guided_pages() -> tuple[AuthoringPage, ...]:
    """The workflow-first TiFFT sequence, expressed solely as generic data."""
    return (
        _page(
            "tifft-grid",
            "Grid",
            "Set the periodic voxel grid before choosing a microstructure.",
            (
                _field("/name", "Simulation name", exposure=ExposureLevel.ESSENTIAL),
                _field(
                    "/grid/dims",
                    "Number of voxels",
                    description="Three positive voxel counts in x, y, and z.",
                    exposure=ExposureLevel.ESSENTIAL,
                    widget=_widget("vector", length=3, labels=("nx", "ny", "nz")),
                ),
                _field("/grid/spacing", "Voxel spacing", exposure=ExposureLevel.ESSENTIAL),
                _field("/grid/periodic", "Periodic grid"),
            ),
            completion=(
                CompletionHint(pointer="/grid/dims", message="Set three grid dimensions."),
            ),
        ),
        _page(
            "tifft-microstructure",
            "Microstructure",
            "Choose a generated microstructure or inspect a contained voxel archive.",
            (
                _field(
                    "/microstructure/type",
                    "Microstructure source",
                    exposure=ExposureLevel.ESSENTIAL,
                    catalog_id="tifft.microstructure.types",
                ),
                _field(
                    "/microstructure/params/path",
                    "Voxel file",
                    description=(
                        "The provider inspects the selected .npz archive; Studio never parses voxel data."
                    ),
                    widget=_widget(
                        "resource-picker",
                        resourceKind="voxel_grid",
                        operationId=VOXEL_INSPECT_OPERATION_ID,
                        placeholder="Voxel .npz file",
                    ),
                    visible_when={
                        "op": "equals",
                        "pointer": "/microstructure/type",
                        "value": "voxel_file",
                    },
                ),
                _field(
                    "/microstructure/params/path",
                    "Voxel inspection",
                    description="Dimensions, phase ids, counts, warnings, and phase catalog from the provider.",
                    widget=_widget("resource-inspector", resourceKind="voxel_grid"),
                    visible_when={
                        "op": "equals",
                        "pointer": "/microstructure/type",
                        "value": "voxel_file",
                    },
                ),
                _field(
                    "/microstructure/params",
                    "Microstructure parameters",
                    description="Schema-driven settings for generated or file-backed microstructures.",
                    widget=_widget("field-group"),
                ),
            ),
            completion=(
                CompletionHint(
                    pointer="/microstructure",
                    message="Choose and configure a microstructure source.",
                ),
            ),
        ),
        _page(
            "tifft-loading",
            "Loading",
            "Select a supported control mode and edit its physical tensor components.",
            (
                _field(
                    "/loading/control",
                    "Control mode",
                    exposure=ExposureLevel.ESSENTIAL,
                    catalog_id="tifft.loading.controls",
                ),
                _field(
                    "/loading/components",
                    "Loading components",
                    description=(
                        "Schema-backed component editor. Strain uses six Voigt entries; "
                        "deformation-gradient control uses all nine tensor entries."
                    ),
                    exposure=ExposureLevel.ESSENTIAL,
                    widget=_widget(
                        "collection-card",
                        itemLabel="Component",
                        addLabel="Add component",
                        itemLabelField="field",
                    ),
                ),
                _field(
                    "/loading/schedule",
                    "Loading schedule",
                    exposure=ExposureLevel.ADVANCED,
                    catalog_id="tifft.loading.schedules",
                ),
            ),
            completion=(
                CompletionHint(
                    pointer="/loading/components", message="Define the required loading components."
                ),
            ),
        ),
        _page(
            "tifft-physics-materials",
            "Physics and materials",
            "Choose the formulation and assign one material card to each inspected voxel phase.",
            (
                _field(
                    "/physics/mechanics/formulation",
                    "Mechanics formulation",
                    exposure=ExposureLevel.ESSENTIAL,
                    catalog_id="tifft.physics.formulations",
                ),
                _field(
                    "/physics/damage/model",
                    "Damage model",
                    catalog_id="tifft.damage.models",
                ),
                _field(
                    "/physics/damage/coupling",
                    "Damage coupling",
                    catalog_id="tifft.damage.couplings",
                ),
                _field(
                    "/physics/damage/frozen",
                    "Frozen damage",
                    description=(
                        "Hold the seeded initial_damage fixed and never solve the phase field "
                        "(one mechanical solve per step). Requires initial_damage."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                ),
                _field(
                    "/physics/damage/a1_latch",
                    FIELD_TITLES["DamagePhysicsConfig.a1_latch"],
                    description=(
                        "'monotone' latches the un-initiated Wu coefficient; a different "
                        "constitutive response, recorded in the run manifest."
                    ),
                    exposure=ExposureLevel.EXPERT,
                ),
                _field(
                    "/materials",
                    "Materials",
                    description=(
                        "Material ids can be selected from the phase catalog returned by voxel inspection."
                    ),
                    exposure=ExposureLevel.ESSENTIAL,
                    widget=_widget(
                        "collection-card",
                        itemLabel="Material phase",
                        addLabel="Add material phase",
                        itemLabelField="id",
                        itemWidgets=(
                            {
                                "pointer": "id",
                                "name": "resource-reference",
                                "major": 1,
                                "catalogMatch": "phase_ids",
                                "label": "Voxel phase id",
                            },
                        ),
                    ),
                ),
                _field(
                    "/materials/0/type",
                    "Material model",
                    catalog_id="tifft.material.types",
                    visible_when={"op": "exists", "pointer": "/materials/0"},
                ),
                _field(
                    "/materials/0/orientation/palette/0/R",
                    "Rotation matrix R",
                    description="Optional 3×3 material-to-global orientation matrix.",
                    widget=_widget("tensor", rows=3, columns=3),
                    exposure=ExposureLevel.EXPERT,
                    visible_when={"op": "exists", "pointer": "/materials/0"},
                ),
                _field(
                    "/materials/0/PF_model/pf_type",
                    "Crack driving energy",
                    description=(
                        "Crack drive for this phase. 'modal_amor' is only accepted as a "
                        "matched pair with mechanical_degradation='modal_amor'."
                    ),
                    catalog_id="tifft.pf.types",
                    visible_when={"op": "exists", "pointer": "/materials/0/PF_model"},
                ),
                _field(
                    "/materials/0/PF_model/mechanical_degradation",
                    "Stress degradation split",
                    description=("Stress and tangent degradation for this phase's pure voxels."),
                    catalog_id="tifft.pf.mechanical-degradations",
                    visible_when={"op": "exists", "pointer": "/materials/0/PF_model"},
                ),
                _field(
                    "/materials/0/PF_model/allow_split_mismatch",
                    FIELD_TITLES["PFModelParams.allow_split_mismatch"],
                    description=(
                        "EXPERIMENTAL escape hatch: run modal_amor on only one of "
                        "pf_type / mechanical_degradation. It breaks "
                        "sigma = d psi / d eps on purpose and the run manifest records it."
                    ),
                    exposure=ExposureLevel.EXPERT,
                    visible_when={"op": "exists", "pointer": "/materials/0/PF_model"},
                ),
                _field(
                    "/materials/0/PF_model/combo_scalar_fallback",
                    FIELD_TITLES["PFModelParams.combo_scalar_fallback"],
                    description=(
                        "Disclosed opt-in for a modal_amor phase that also feeds a "
                        "composite boxel: those boxels fall back to the homogenized "
                        "scalar g(phi)*C_eff path. Without it the composite pairing is "
                        "fail-closed. Settable only with "
                        "mechanical_degradation='modal_amor'."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                    visible_when={
                        "op": "equals",
                        "pointer": "/materials/0/PF_model/mechanical_degradation",
                        "value": "modal_amor",
                    },
                ),
                _field(
                    "/materials/0/PF_model/params/dev_degradation_beta",
                    "Deviatoric degradation exponent beta",
                    description=(
                        "Rate scaling of a second degradation function on the traceless "
                        "modal-Amor modes from the same damage variable: "
                        "g_dev = kappa + (1 - kappa) * omega(phi)**beta. beta = 1.0 "
                        "switches it off and reproduces a single-g run bit-identically. "
                        "Requires the matched modal_amor pair."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                    visible_when={
                        "op": "equals",
                        "pointer": "/materials/0/PF_model/mechanical_degradation",
                        "value": "modal_amor",
                    },
                ),
                _field(
                    "/materials/0/PF_model/params/model",
                    "Phase-field family",
                    description=(
                        "Crack-density / degradation family of this material's phase "
                        "field. 'smeared_cohesive' turns the material into a yarn with "
                        "ONE fixed fiber-parallel cohesive crack plane and requires the "
                        "yarn_cohesive block (pf_type 'spall', isotropic mechanics)."
                    ),
                    catalog_id="tifft.pf.material-families",
                    visible_when={"op": "exists", "pointer": "/materials/0/PF_model/params"},
                ),
                _field(
                    "/materials/0/PF_model/params/yarn_cohesive/normal",
                    "Crack plane normal",
                    description=(
                        "Lattice-frame normal of the fiber-parallel plane the yarn "
                        "splits on: WARP fibers along x -> (0, 1, 0); WEFT fibers along "
                        "y -> (1, 0, 0); through-thickness -> (0, 0, 1). Unitized."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                    visible_when={
                        "op": "equals",
                        "pointer": "/materials/0/PF_model/params/model",
                        "value": "smeared_cohesive",
                    },
                ),
                _field(
                    "/materials/0/PF_model/params/yarn_cohesive/sigma_n",
                    "Transverse tensile strength",
                    description=(
                        "Mode-I strength of the crack plane (MPa): the plane nucleates "
                        "at |t| = f_t(B). sigma_s, G_IIc, bk_eta and beta default to the "
                        "neutral values (sigma_s = sigma_n, G_IIc = Gc, 1, 100)."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                    visible_when={
                        "op": "equals",
                        "pointer": "/materials/0/PF_model/params/model",
                        "value": "smeared_cohesive",
                    },
                ),
                _field(
                    "/materials/0/PF_model/params/yarn_cohesive/fiber_rupture/fiber_axis",
                    "Fiber-rupture plane: fiber axis",
                    description=(
                        "Adds the tensile fiber-rupture plane (a second, independent "
                        "damage channel phi_F on this yarn's voxels). Lattice-frame fiber "
                        "axis a = the rupture-plane normal; must be orthogonal to the "
                        "transverse crack normal (WARP along x -> (1, 0, 0))."
                    ),
                    exposure=ExposureLevel.EXPERT,
                    visible_when={
                        "op": "equals",
                        "pointer": "/materials/0/PF_model/params/model",
                        "value": "smeared_cohesive",
                    },
                ),
                _field(
                    "/materials/0/PF_model/params/yarn_cohesive/fiber_rupture/X_t",
                    "Fiber-rupture plane: axial strength X_t",
                    description=(
                        "Fiber-direction tensile strength (MPa). Initiation is by the "
                        "normal traction only (pure longitudinal shear never initiates); "
                        "after initiation the plane degrades under the full drive. G_Ic is "
                        "the rupture toughness per unit surface; ell, kappa default to the "
                        "yarn's, beta to 100, crack_density to 'single_surface'."
                    ),
                    exposure=ExposureLevel.EXPERT,
                    visible_when={
                        "op": "equals",
                        "pointer": "/materials/0/PF_model/params/model",
                        "value": "smeared_cohesive",
                    },
                ),
                _field(
                    "/materials/0/PF_model/params/yarn_cohesive/fiber_rupture/G_Ic",
                    "Fiber-rupture plane: toughness G_Ic",
                    description="Fiber-rupture toughness per unit rupture surface (N/mm).",
                    exposure=ExposureLevel.EXPERT,
                    visible_when={
                        "op": "equals",
                        "pointer": "/materials/0/PF_model/params/model",
                        "value": "smeared_cohesive",
                    },
                ),
                _field(
                    "/materials/0/PF_model/params/yarn_cohesive/crack_spacing",
                    "Crack spacing",
                    description=(
                        "s_c (length): eta_Gamma = 1/s_c. Omit for one plane per voxel "
                        "across the voxel extent along the normal. A modeling parameter "
                        "(the dissipated energy per volume scales as 1/s_c) -- sweep it."
                    ),
                    exposure=ExposureLevel.EXPERT,
                    visible_when={
                        "op": "equals",
                        "pointer": "/materials/0/PF_model/params/model",
                        "value": "smeared_cohesive",
                    },
                ),
                _field(
                    "/composite_boxel/pf/model",
                    "Composite-boxel phase-field family",
                    description=(
                        "Phase-field family of the COMPOSITE population, chosen "
                        "independently of the pure voxels. 'smeared_cohesive' puts the "
                        "mixed-mode cohesive law on the interface of every pair boxel "
                        "(requires sigma_n and E)."
                    ),
                    catalog_id="tifft.composite.pf-families",
                    visible_when={"op": "exists", "pointer": "/composite_boxel/pf"},
                ),
                _field(
                    "/composite_boxel/pf/sigma_n",
                    "Interface tensile strength",
                    description=(
                        "Interface strength (MPa) of the smeared_cohesive composite "
                        "family; sigma_s, G_IIc, bk_eta, beta default to the neutral "
                        "triple + beta = 100."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                    visible_when={
                        "op": "equals",
                        "pointer": "/composite_boxel/pf/model",
                        "value": "smeared_cohesive",
                    },
                ),
            ),
            completion=(
                CompletionHint(
                    pointer="/materials", message="Define material data for every phase in use."
                ),
            ),
            questions=QUESTIONS,
            questions_unmatched=QUESTIONS_UNMATCHED,
        ),
        _page(
            "tifft-fft-solver",
            "FFT and solver",
            "Select source-backed FFT and iterative-solver configurations.",
            (
                _field(
                    "/solver/fft/backend",
                    "FFT backend",
                    description="Direct cuFFT is stable in FP64 and experimental in FP32.",
                    exposure=ExposureLevel.ESSENTIAL,
                    catalog_id="tifft.fft.backends",
                ),
                _field(
                    "/solver/fft/mechanical_backend",
                    "Mechanical FFT storage",
                    description="cuFFT field storage is stable in FP64 and experimental in FP32.",
                ),
                _field(
                    "/solver/fft/phase_backend",
                    "Phase-field FFT storage",
                    description="cuFFT field storage is stable in FP64 and experimental in FP32.",
                ),
                _field(
                    "/solver/fft/mechanical_scheme",
                    "Mechanical Green-operator scheme",
                    catalog_id="tifft.fft.schemes",
                ),
                _field(
                    "/solver/fft/phase_field_scheme",
                    "Phase-field frequency scheme",
                    catalog_id="tifft.fft.phase-field-schemes",
                ),
                _field("/solver/fft/nyquist", "Nyquist convention", catalog_id="tifft.fft.nyquist"),
                _field(
                    "/solver/mechanical/linear_solver",
                    "Mechanical linear solver",
                    catalog_id="tifft.solver.mechanical.linear",
                ),
                _field(
                    "/solver/mechanical/preconditioner",
                    "Mechanical preconditioner",
                    catalog_id="tifft.solver.preconditioners",
                ),
                _field(
                    "/solver/mechanical/composite_jacobian_policy",
                    "Composite-boxel Jacobian policy",
                    description=(
                        "Solver-only operator selection on small-strain composite-boxel "
                        "decks. It never changes the stress update."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                    catalog_id="tifft.solver.mechanical.composite-jacobian",
                ),
                _field(
                    "/solver/mechanical/composite_jacobian_floor",
                    "Composite-boxel Jacobian floor",
                    description=(
                        "Required in (0, 1] when the policy is 'floor', and rejected "
                        "with every other policy."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                    visible_when={
                        "op": "equals",
                        "pointer": "/solver/mechanical/composite_jacobian_policy",
                        "value": "floor",
                    },
                ),
                _field(
                    "/solver/mechanical/nk_line_search",
                    "Newton-Krylov line search",
                    description="Enable the Armijo backtracking line search on the outer Newton step.",
                    exposure=ExposureLevel.ADVANCED,
                ),
                _field(
                    "/solver/mechanical/nk_armijo_c1",
                    "Armijo decrease constant c1",
                    description="Strictly between 0 and 1; the TiFFT default is 1e-4.",
                    exposure=ExposureLevel.EXPERT,
                    visible_when={
                        "op": "equals",
                        "pointer": "/solver/mechanical/nk_line_search",
                        "value": True,
                    },
                ),
                _field(
                    "/solver/mechanical/nk_armijo_rho",
                    "Armijo backtracking factor rho",
                    description="Strictly between 0 and 1; the TiFFT default is 0.5.",
                    exposure=ExposureLevel.EXPERT,
                    visible_when={
                        "op": "equals",
                        "pointer": "/solver/mechanical/nk_line_search",
                        "value": True,
                    },
                ),
                _field(
                    "/solver/mechanical/nk_eta_choice",
                    "Krylov tolerance strategy",
                    description=(
                        "TiFFT defaults to 'constant' rather than the tisolvers library "
                        "default, because loose forcing stalls the plastic operator."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                    catalog_id="tifft.solver.mechanical.nk-eta",
                ),
                _field(
                    "/solver/mechanical/nk_eta_constant",
                    "Constant Krylov tolerance",
                    description="Positive Krylov relative tolerance; the TiFFT default is 1e-8.",
                    exposure=ExposureLevel.EXPERT,
                    visible_when={
                        "op": "equals",
                        "pointer": "/solver/mechanical/nk_eta_choice",
                        "value": "constant",
                    },
                ),
                _field(
                    "/solver/mechanical/nk_krylov_maxiter",
                    "Krylov limit per Newton step",
                    description=(
                        "Positive per-Newton-step Krylov iteration cap. Unset falls back "
                        "to solver.mechanical.krylov_maxiter."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                ),
                _field(
                    "/solver/mechanical/krylov_restart",
                    "GMRES restart length",
                    description=(
                        "Restart length for solver.mechanical.linear_solver='gmres' or "
                        "'fgmres'. The default is 20."
                    ),
                    exposure=ExposureLevel.ADVANCED,
                    visible_when={
                        "op": "in",
                        "pointer": "/solver/mechanical/linear_solver",
                        "value": ["gmres", "fgmres"],
                    },
                ),
                _field(
                    "/solver/mechanical/krylov_max_restart",
                    "Largest GMRES restart length",
                    description=(
                        "Krylov basis allocation ceiling for gmres/fgmres (>= the restart "
                        "length, at most 100); unset uses min(2 * restart, 100)."
                    ),
                    exposure=ExposureLevel.EXPERT,
                    visible_when={
                        "op": "in",
                        "pointer": "/solver/mechanical/linear_solver",
                        "value": ["gmres", "fgmres"],
                    },
                ),
                _field("/solver/time", "Time stepping", widget=_widget("field-group")),
                _field("/solver/damage", "Damage solver", widget=_widget("field-group")),
                _field(
                    "/solver/damage/kkt_rms_tol",
                    FIELD_TITLES["DamageSolverConfig.kkt_rms_tol"],
                    description=(
                        "Optional second KKT gate on the RMS of the natural map; requires kkt_tol."
                    ),
                    exposure=ExposureLevel.EXPERT,
                ),
                _field(
                    "/solver/damage/phi_solver/preconditioner",
                    "Phase-field CG preconditioner",
                    description=(
                        "'history_spectral' preconditions the unconstrained AT2 history CG "
                        "solve; 'none' and 'diagonal' run plain CG."
                    ),
                    exposure=ExposureLevel.EXPERT,
                ),
            ),
            completion=(
                CompletionHint(pointer="/solver/time", message="Set the simulation time controls."),
            ),
        ),
        _page(
            "tifft-output-run",
            "Output and run",
            "Configure output now; structured TiFFT execution is intentionally unavailable until T4-3.",
            (
                _field(
                    "/output/format",
                    "File format",
                    exposure=ExposureLevel.ESSENTIAL,
                    catalog_id="tifft.output.formats",
                ),
                _field("/output/fields", "Output fields", catalog_id="tifft.output.fields"),
                _field("/output", "Output", widget=_widget("field-group")),
                _field("/optimization", "Precision and device", widget=_widget("field-group")),
                _field(
                    "/optimization/stub_dead_staging_fields",
                    "Drop unused staging fields",
                    description="Saves three full-grid tensor allocations the FFT path never reads.",
                    exposure=ExposureLevel.EXPERT,
                ),
                _field(
                    "/debug",
                    "Diagnostics",
                    widget=_widget("field-group"),
                    exposure=ExposureLevel.ADVANCED,
                ),
            ),
        ),
    )


def _expert_view() -> AuthoringView:
    return AuthoringView(
        id="tifft-expert",
        title="Complete TiFFT document",
        description="Schema-driven complete editor when guided configuration is not a fit.",
        pages=(
            _page(
                "tifft-expert-document",
                "Complete document",
                "All TiFFT configuration sections remain editable through the generic schema editor.",
                tuple(
                    _field(pointer, label, exposure=ExposureLevel.EXPERT)
                    for pointer, label in (
                        ("/name", "Simulation name"),
                        ("/grid", "Grid"),
                        ("/microstructure", "Microstructure"),
                        ("/loading", "Loading"),
                        ("/physics", "Physics"),
                        ("/materials", "Materials"),
                        ("/solver", "Solver"),
                        ("/composite_boxel", "Composite boxels"),
                        ("/output", "Output"),
                        ("/optimization", FIELD_TITLES["SimConfig.optimization"]),
                        ("/debug", "Diagnostics"),
                        ("/parallel", "Parallel run"),
                        ("/restart", "Checkpoint and restart"),
                        ("/allow_experimental", "Allow experimental options"),
                        (
                            "/allow_pfczm_nonconvex_onset",
                            "Allow non-convex damage onset",
                        ),
                    )
                ),
            ),
        ),
    )


def build_authoring_profile() -> AuthoringProfile:
    """Return the guided profile and generic complete-document fallback.

    Fields the schema marks experimental are left out of the guided view; the complete
    document view still edits them.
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
                    id="tifft-guided",
                    title="Guided TiFFT setup",
                    description="Workflow-first FFT-Galerkin authoring from the live TiFFT schema.",
                    pages=_guided_pages(),
                ),
                bundle.root,
            ),
            _expert_view(),
        ),
    )


__all__ = ["build_authoring_profile"]
