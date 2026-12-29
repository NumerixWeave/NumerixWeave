"""TiFFT capability manifest and document-lifecycle implementation."""

from __future__ import annotations

from pathlib import Path

from nw_capabilities.contracts import (
    AppManifest,
    AuthoringProfile,
    CapabilitySpec,
    Catalog,
    CoreCapability,
    DocumentEnvelope,
    DocumentSource,
    DomainVersions,
    ErrorCode,
    ErrorEnvelope,
    EvaluationResult,
    MigrationOutcome,
    MigrationResult,
    OperationRequest,
    OperationResult,
    OperationSpec,
    ParseResult,
    RecognitionCandidate,
    RecoveryHint,
    RenderProfile,
    RenderResult,
    RunOptions,
    RunOptionsDescriptor,
    RunSpec,
    SchemaBundle,
    SchemaRef,
    SemanticVersion,
    SourceFormat,
    SupportMaturity,
    Template,
    Workflow,
    refuse_incompatible_major,
)

from .authoring import build_authoring_profile
from .catalogs import build_catalogs, build_templates, build_workflows
from .documents import (
    APP_ID,
    DOCUMENT_VERSION,
    SCHEMA_ID,
    evaluate_document,
    normalize_document,
    parse_document,
    recognize_document,
    render_document,
    schema_bundle,
)
from .operations import (
    invoke_tifft_operation,
    operation_schema_bundles,
    operation_specs,
)
from .runs import prepare_tifft_run, tifft_run_options

_V1 = SemanticVersion(major=1, minor=0, patch=0)
# Minor version 1 added run options.
_V1_1 = SemanticVersion(major=1, minor=1, patch=0)


def _versions() -> DomainVersions:
    return DomainVersions(
        protocol=_V1,
        provider=_V1_1,
        document_schema=DOCUMENT_VERSION,
        authoring_profile=_V1,
        run_event=_V1,
        widget=_V1,
    )


def _capability(
    capability_id: str,
    title: str,
    *,
    maturity: SupportMaturity = SupportMaturity.STABLE,
    available: bool = True,
    unavailable_reason: str = "",
) -> CapabilitySpec:
    return CapabilitySpec(
        id=capability_id,
        title=title,
        contract_version=_V1,
        maturity=maturity,
        available=available,
        unavailable_reason=unavailable_reason,
    )


class TifftCapabilityProvider:
    """App-owned adapter over TiFFT's authoritative configuration behavior."""

    def __init__(self, *, repository_root: str | Path | None = None) -> None:
        self._repository_root = (
            Path(repository_root).expanduser().resolve()
            if repository_root is not None
            else Path.cwd().resolve()
        )

    def manifest(self) -> AppManifest:
        descriptor = __import__("tifft_capability_descriptor").registration().descriptor
        schema = schema_bundle()
        return AppManifest(
            app_id=APP_ID,
            title="TiFFT FFT-Galerkin micromechanics",
            description="TiFFT configuration authoring, validation, and local simulation preparation.",
            versions=_versions(),
            provider=descriptor,
            document_formats=(SourceFormat.YAML,),
            document_schemas=(
                SchemaRef(schema_id=SCHEMA_ID, version=DOCUMENT_VERSION, revision=schema.revision),
            ),
            capabilities=(
                _capability(CoreCapability.DOCUMENT_RECOGNIZE, "Recognize TiFFT YAML"),
                _capability(CoreCapability.DOCUMENT_PARSE, "Parse TiFFT YAML"),
                _capability(CoreCapability.DOCUMENT_EVALUATE, "Evaluate TiFFT configuration"),
                _capability(
                    CoreCapability.DOCUMENT_MIGRATE,
                    "Migrate TiFFT configuration",
                    maturity=SupportMaturity.BETA,
                ),
                _capability(
                    CoreCapability.DOCUMENT_RENDER,
                    "Render canonical TiFFT YAML",
                    maturity=SupportMaturity.BETA,
                ),
                _capability(
                    CoreCapability.AUTHORING_PROFILE,
                    "Guided TiFFT authoring",
                    maturity=SupportMaturity.BETA,
                ),
                _capability(
                    CoreCapability.CATALOG_LIST,
                    "TiFFT catalogs",
                    maturity=SupportMaturity.BETA,
                ),
                _capability(
                    CoreCapability.TEMPLATE_LIST,
                    "TiFFT templates",
                    maturity=SupportMaturity.BETA,
                ),
                _capability(
                    CoreCapability.OPERATION_INVOKE,
                    "TiFFT operations",
                    maturity=SupportMaturity.BETA,
                ),
                _capability(
                    "voxel.inspect",
                    "Inspect TiFFT voxel archives",
                    maturity=SupportMaturity.BETA,
                ),
                _capability(
                    "phase_field.anisotropic_ell",
                    "Per-axis phase-field regularization length",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    "phase_field.frozen_damage",
                    "Seeded damage held fixed (no phase-field solve)",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    "mechanics.anderson_fixed_point",
                    "Anderson-accelerated reference-medium fixed point for the mechanical solve",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    "parallel.x_slab",
                    "Elastic, plastic, finite-strain and fracture runs on a grid cut along x, one slab per rank",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    "phase_field.composite_bulk_pf",
                    "Bulk phase field on pure and pair composite boxels beside the interface CZM",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    "solver.variational_energy",
                    "Incremental-energy route on composite boxel lattices (certified minimization)",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    "phase_field.coupled_corrections",
                    "Fixed-strain reduced cohesive / fiber damage corrections between stagger passes",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    "phase_field.a1_latch_monotone",
                    "Monotone smeared-cohesive a1 latch (material response change)",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    "phase_field.composite_smeared_cohesive",
                    "Smeared mixed-mode cohesive interface on composite pair boxels",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    "phase_field.yarn_cohesive",
                    "Transverse fixed-crack cohesive plane inside a yarn material",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    "phase_field.fiber_rupture",
                    "Tensile fiber-rupture plane inside a yarn material (second damage channel)",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _capability(
                    CoreCapability.RUN_EXECUTE,
                    "Run TiFFT locally",
                ),
            ),
        )

    def schemas(self) -> tuple[SchemaBundle, ...]:
        return (schema_bundle(), *operation_schema_bundles())

    def authoring_profile(self) -> AuthoringProfile:
        return build_authoring_profile()

    def catalogs(self) -> tuple[Catalog, ...]:
        return build_catalogs()

    def templates(self) -> tuple[Template, ...]:
        return build_templates(repository_root=self._repository_root)

    def workflows(self) -> tuple[Workflow, ...]:
        return build_workflows(repository_root=self._repository_root)

    def operations(self) -> tuple[OperationSpec, ...]:
        return operation_specs()

    def recognize(
        self,
        content: bytes,
        source: DocumentSource | None = None,
    ) -> RecognitionCandidate:
        return recognize_document(content, source)

    def parse(self, content: bytes, source: DocumentSource) -> ParseResult:
        return parse_document(content, source)

    def evaluate(self, document: DocumentEnvelope) -> EvaluationResult:
        return evaluate_document(document)

    def migrate(
        self,
        document: DocumentEnvelope,
        target_version: SemanticVersion,
    ) -> MigrationResult:
        if target_version.major != document.schema_version.major:
            return refuse_incompatible_major(
                app_id=APP_ID,
                from_version=document.schema_version,
                to_version=target_version,
                producer_version=_V1,
            )
        if target_version == document.schema_version == DOCUMENT_VERSION:
            return MigrationResult(
                outcome=MigrationOutcome.UNCHANGED,
                from_app_id=APP_ID,
                to_app_id=APP_ID,
                from_version=document.schema_version,
                to_version=target_version,
                document=document,
            )
        return MigrationResult(
            outcome=MigrationOutcome.UNSUPPORTED,
            from_app_id=APP_ID,
            to_app_id=APP_ID,
            from_version=document.schema_version,
            to_version=target_version,
            error=ErrorEnvelope(
                code=ErrorCode.CAPABILITY_UNAVAILABLE,
                message="TiFFT currently supports only no-op migration of schema 1.0.",
                details={
                    "from_version": str(document.schema_version),
                    "to_version": str(target_version),
                },
                producer_version=_V1,
                recovery_hints=(
                    RecoveryHint(
                        action="use_supported_document_version",
                        message="Open or save this document as TiFFT schema version 1.0.",
                    ),
                ),
            ),
        )

    def normalize(self, document: DocumentEnvelope) -> DocumentEnvelope:
        return normalize_document(document, repository_root=self._repository_root)

    def render(
        self,
        document: DocumentEnvelope,
        profile: RenderProfile,
        format: SourceFormat,
    ) -> RenderResult:
        return render_document(document, profile, format)

    def invoke_operation(self, request: OperationRequest) -> OperationResult:
        return invoke_tifft_operation(
            request,
            repository_root=self._repository_root,
        )

    def run_options(self) -> RunOptionsDescriptor:
        return tifft_run_options()

    def prepare_run(self, document: DocumentEnvelope, options: RunOptions | None = None) -> RunSpec:
        return prepare_tifft_run(document, repository_root=self._repository_root, options=options)


__all__ = ["TifftCapabilityProvider"]
