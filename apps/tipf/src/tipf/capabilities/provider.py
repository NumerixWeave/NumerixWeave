"""TiPF capability manifest and provider implementation."""

from __future__ import annotations

from pathlib import Path

from nw_capabilities.contracts import (
    AppManifest,
    AuthoringProfile,
    CapabilitySpec,
    Catalog,
    CoreCapability,
    Diagnostic,
    DiagnosticSource,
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
    Severity,
    SourceFormat,
    SupportMaturity,
    Template,
    Workflow,
)

from .authoring import build_authoring_profile
from .catalogs import build_catalogs
from .documents import (
    APP_ID,
    DOCUMENT_VERSION,
    LEGACY_SCHEMA_ID,
    LEGACY_VERSION,
    SCHEMA_ID,
    evaluate_document,
    legacy_schema_bundle,
    normalize_document,
    parse_document,
    recognize_document,
    render_document,
    schema_bundle,
)
from .legacy import migrate_legacy_document
from .operations import invoke_tipf_operation, operation_schema_bundles, operation_specs
from .runs import prepare_tipf_run, tipf_run_options
from .templates import build_templates, build_workflows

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


class TipfCapabilityProvider:
    """App-owned adapter over TiPF configuration and registry authorities."""

    def __init__(self, *, repository_root: str | Path | None = None) -> None:
        self._repository_root = (
            Path(repository_root).expanduser().resolve()
            if repository_root is not None
            else Path.cwd().resolve()
        )

    def manifest(self) -> AppManifest:
        descriptor = __import__("tipf_capability_descriptor").registration().descriptor
        current = schema_bundle()
        legacy = legacy_schema_bundle()
        return AppManifest(
            app_id=APP_ID,
            title="TiPF phase-field simulation",
            description=(
                "Moving interfaces between phases or grains, with diffusion of a dissolved element."
            ),
            versions=_versions(),
            provider=descriptor,
            document_formats=(SourceFormat.YAML, SourceFormat.JSON),
            document_schemas=(
                SchemaRef(
                    schema_id=SCHEMA_ID,
                    version=DOCUMENT_VERSION,
                    revision=current.revision,
                ),
                SchemaRef(
                    schema_id=LEGACY_SCHEMA_ID,
                    version=LEGACY_VERSION,
                    revision=legacy.revision,
                ),
            ),
            authoring_profile_id="tipf.schema-v2",
            capabilities=(
                _capability(CoreCapability.DOCUMENT_RECOGNIZE, "Recognize TiPF YAML/JSON"),
                _capability(CoreCapability.DOCUMENT_PARSE, "Parse TiPF YAML/JSON"),
                _capability(CoreCapability.DOCUMENT_EVALUATE, "Evaluate TiPF configuration"),
                _capability(
                    CoreCapability.DOCUMENT_MIGRATE,
                    "Migrate archived TiPF cases",
                    maturity=SupportMaturity.BETA,
                ),
                _capability(CoreCapability.DOCUMENT_RENDER, "Render canonical TiPF YAML/JSON"),
                _capability(CoreCapability.AUTHORING_PROFILE, "Schema-backed TiPF authoring"),
                _capability(CoreCapability.CATALOG_LIST, "TiPF model and boundary catalogs"),
                _capability(CoreCapability.TEMPLATE_LIST, "Classified TiPF demo templates"),
                _capability(CoreCapability.OPERATION_INVOKE, "Invoke TiPF resource operations"),
                _capability("model.capabilities", "Model-aware arity and boundary validation"),
                _capability("resource.microstructure.inspect", "Inspect voxel microstructures"),
                _capability(
                    CoreCapability.RUN_EXECUTE,
                    "Run TiPF locally",
                ),
            ),
        )

    def schemas(self) -> tuple[SchemaBundle, ...]:
        return (schema_bundle(), legacy_schema_bundle(), *operation_schema_bundles())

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
        if target_version == document.schema_version == DOCUMENT_VERSION:
            return MigrationResult(
                outcome=MigrationOutcome.UNCHANGED,
                from_app_id=APP_ID,
                to_app_id=APP_ID,
                from_version=document.schema_version,
                to_version=target_version,
                document=document,
            )
        if document.schema_version != LEGACY_VERSION or target_version != DOCUMENT_VERSION:
            return MigrationResult(
                outcome=MigrationOutcome.UNSUPPORTED,
                from_app_id=APP_ID,
                to_app_id=APP_ID,
                from_version=document.schema_version,
                to_version=target_version,
                error=ErrorEnvelope(
                    code=ErrorCode.CAPABILITY_UNAVAILABLE,
                    message="TiPF supports only explicit legacy-flat-case to schema 2.0 migration.",
                    details={
                        "from_version": str(document.schema_version),
                        "to_version": str(target_version),
                    },
                    producer_version=_V1,
                    recovery_hints=(
                        RecoveryHint(
                            action="use_supported_document_version",
                            message="Select a legacy flat TiPF case and target schema version 2.0.",
                        ),
                    ),
                ),
            )
        if not isinstance(document.authored, dict):
            return self._migration_failure(
                document, target_version, "Legacy content must be a mapping."
            )
        try:
            authored, messages = migrate_legacy_document(document.authored)
        except (KeyError, TypeError, ValueError) as exception:
            return self._migration_failure(document, target_version, str(exception))
        migrated = DocumentEnvelope(
            app_id=APP_ID,
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
            authored=authored,
            source=document.source,
        )
        warnings = tuple(
            Diagnostic(
                code="tipf.migration.review_required",
                severity=Severity.WARNING,
                message=message,
                source=DiagnosticSource.MIGRATION,
                pointer=("/physics/initial_condition" if "Initialization_case" in message else ""),
            )
            for message in messages
        )
        return MigrationResult(
            outcome=MigrationOutcome.MIGRATED,
            from_app_id=APP_ID,
            to_app_id=APP_ID,
            from_version=document.schema_version,
            to_version=target_version,
            document=migrated,
            warnings=warnings,
            lossless=False,
        )

    @staticmethod
    def _migration_failure(
        document: DocumentEnvelope,
        target_version: SemanticVersion,
        message: str,
    ) -> MigrationResult:
        return MigrationResult(
            outcome=MigrationOutcome.UNSUPPORTED,
            from_app_id=APP_ID,
            to_app_id=APP_ID,
            from_version=document.schema_version,
            to_version=target_version,
            error=ErrorEnvelope(
                code=ErrorCode.CAPABILITY_UNAVAILABLE,
                message=f"TiPF legacy migration could not proceed: {message}",
                producer_version=_V1,
                recovery_hints=(
                    RecoveryHint(
                        action="repair_legacy_document",
                        message="Resolve the named legacy field and retry the explicit migration.",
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
        return invoke_tipf_operation(
            request,
            repository_root=self._repository_root,
        )

    def run_options(self) -> RunOptionsDescriptor:
        return tipf_run_options()

    def prepare_run(self, document: DocumentEnvelope, options: RunOptions | None = None) -> RunSpec:
        return prepare_tipf_run(document, repository_root=self._repository_root, options=options)


__all__ = ["TipfCapabilityProvider"]
