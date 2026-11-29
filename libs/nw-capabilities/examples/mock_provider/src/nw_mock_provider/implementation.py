"""Small complete implementation used by provider and client conformance."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from nw_capabilities.conformance import ProviderConformanceFixture
from nw_capabilities.contracts import (
    ActionRef,
    AppManifest,
    ArtifactDeclaration,
    AuthoringBlock,
    AuthoringField,
    AuthoringPage,
    AuthoringProfile,
    AuthoringView,
    CapabilitySpec,
    Catalog,
    CatalogEntry,
    CompatibilityPredicate,
    CoreCapability,
    Diagnostic,
    DiagnosticSource,
    DocumentBody,
    DocumentEnvelope,
    DocumentSource,
    DomainVersions,
    EvaluationResult,
    MigrationOutcome,
    MigrationResult,
    OperationRequest,
    OperationResult,
    OperationSpec,
    ParseResult,
    ProviderDescriptor,
    RecognitionCandidate,
    RecognitionConfidence,
    RenderProfile,
    RenderResult,
    RunSpec,
    SchemaBundle,
    SchemaRef,
    SemanticVersion,
    Severity,
    SourceFormat,
    StagingAction,
    StagingEntry,
    Template,
    Workflow,
    WorkflowStep,
    refuse_incompatible_major,
)

APP_ID = "mockapp"
PROVIDER_ID = "mockapp-provider"
SCHEMA_ID = "https://numerixweave.invalid/schemas/mockapp/case"
OPERATION_ID = "document.inspect"
V1 = SemanticVersion(major=1, minor=0, patch=0)
REVISION = "mockapp-provider-0.1.0"


def _descriptor() -> ProviderDescriptor:
    return ProviderDescriptor(
        provider_id=PROVIDER_ID,
        distribution="nw-mock-provider",
        distribution_version="0.1.0",
        provider_api_version=V1,
        revision=REVISION,
    )


def _versions() -> DomainVersions:
    return DomainVersions(
        protocol=V1,
        provider=V1,
        document_schema=V1,
        authoring_profile=V1,
        run_event=V1,
        widget=V1,
    )


class MockProvider:
    def manifest(self) -> AppManifest:
        capabilities = tuple(
            CapabilitySpec(id=capability, title=capability, contract_version=V1)
            for capability in (
                CoreCapability.DOCUMENT_RECOGNIZE,
                CoreCapability.DOCUMENT_PARSE,
                CoreCapability.DOCUMENT_EVALUATE,
                CoreCapability.DOCUMENT_MIGRATE,
                CoreCapability.DOCUMENT_RENDER,
                CoreCapability.AUTHORING_PROFILE,
                CoreCapability.CATALOG_LIST,
                CoreCapability.TEMPLATE_LIST,
                CoreCapability.OPERATION_INVOKE,
                CoreCapability.RUN_EXECUTE,
            )
        )
        return AppManifest(
            app_id=APP_ID,
            title="Mock capability provider",
            versions=_versions(),
            provider=_descriptor(),
            document_formats=(SourceFormat.JSON,),
            document_schemas=(SchemaRef(schema_id=SCHEMA_ID, version=V1, revision=REVISION),),
            capabilities=capabilities,
            authoring_profile_id="mock-authoring",
        )

    def schemas(self) -> tuple[SchemaBundle, ...]:
        return (
            SchemaBundle(
                schema_id=SCHEMA_ID,
                version=V1,
                revision=REVISION,
                root={
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "$id": SCHEMA_ID,
                    "type": "object",
                    "properties": {"mode": {"type": "string"}},
                    "required": ["mode"],
                    "additionalProperties": False,
                },
            ),
        )

    def authoring_profile(self) -> AuthoringProfile:
        return AuthoringProfile(
            app_id=APP_ID,
            profile_version=V1,
            document_schema=SchemaRef(schema_id=SCHEMA_ID, version=V1, revision=REVISION),
            widget_vocabulary_version=V1,
            views=(
                AuthoringView(
                    id="case",
                    title="Case",
                    pages=(
                        AuthoringPage(
                            id="setup",
                            title="Setup",
                            actions=(
                                ActionRef(
                                    action_id="inspect",
                                    title="Inspect",
                                    operation_id=OPERATION_ID,
                                    requires_capability=CoreCapability.OPERATION_INVOKE,
                                ),
                            ),
                            blocks=(
                                AuthoringBlock(
                                    id="main",
                                    title="Main",
                                    fields=(
                                        AuthoringField(
                                            pointer="/mode",
                                            label="Mode",
                                            catalog_id="modes",
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )

    def catalogs(self) -> tuple[Catalog, ...]:
        return (
            Catalog(
                id="modes",
                title="Modes",
                revision=REVISION,
                entries=(
                    CatalogEntry(value="demo", label="Demo"),
                    CatalogEntry(value="verification", label="Verification"),
                ),
            ),
        )

    def templates(self) -> tuple[Template, ...]:
        return (
            Template(
                id="minimal",
                title="Minimal",
                applies_to=CompatibilityPredicate(app_id=APP_ID),
                body=DocumentBody(document={"mode": "demo"}),
                validation_status="valid",
                runnable=True,
                diagnostics=(),
            ),
        )

    def workflows(self) -> tuple[Workflow, ...]:
        return (
            Workflow(
                id="author-and-run",
                title="Author and run",
                applies_to=CompatibilityPredicate(app_id=APP_ID),
                steps=(WorkflowStep(id="author", title="Author", view_id="case"),),
            ),
        )

    def operations(self) -> tuple[OperationSpec, ...]:
        return (OperationSpec(id=OPERATION_ID, title="Inspect document"),)

    def recognize(
        self, content: bytes, source: DocumentSource | None = None
    ) -> RecognitionCandidate:
        del source
        try:
            document = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError):
            score = 0.0
            reason = "content is not JSON"
        else:
            score = 1.0 if isinstance(document, dict) and "mode" in document else 0.25
            reason = "JSON object contains the mock mode field" if score == 1.0 else "JSON content"
        return RecognitionCandidate(
            app_id=APP_ID,
            provider_id=PROVIDER_ID,
            score=score,
            confidence=(RecognitionConfidence.HIGH if score == 1.0 else RecognitionConfidence.LOW),
            reasons=(reason,),
            schema_id=SCHEMA_ID,
            schema_version=V1,
        )

    def parse(self, content: bytes, source: DocumentSource) -> ParseResult:
        try:
            authored = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError) as exception:
            return ParseResult(
                ok=False,
                diagnostics=(
                    Diagnostic(
                        code="mock.parse",
                        severity=Severity.ERROR,
                        message=str(exception),
                        source=DiagnosticSource.PROVIDER,
                    ),
                ),
            )
        return ParseResult(
            ok=True,
            document=DocumentEnvelope(
                app_id=APP_ID,
                schema_id=SCHEMA_ID,
                schema_version=V1,
                authored=authored,
                source=source,
            ),
        )

    def evaluate(self, document: DocumentEnvelope) -> EvaluationResult:
        valid = isinstance(document.authored, dict) and isinstance(
            document.authored.get("mode"), str
        )
        diagnostics = ()
        if not valid:
            diagnostics = (
                Diagnostic(
                    code="mock.mode-required",
                    severity=Severity.ERROR,
                    message="mode must be a string",
                    source=DiagnosticSource.SCHEMA,
                    pointer="/mode",
                ),
            )
        return EvaluationResult(valid=valid, document=document, diagnostics=diagnostics)

    def migrate(
        self, document: DocumentEnvelope, target_version: SemanticVersion
    ) -> MigrationResult:
        if target_version.major != document.schema_version.major:
            return refuse_incompatible_major(
                app_id=APP_ID,
                from_version=document.schema_version,
                to_version=target_version,
                producer_version=V1,
            )
        if target_version == document.schema_version:
            return MigrationResult(
                outcome=MigrationOutcome.UNCHANGED,
                from_app_id=APP_ID,
                to_app_id=APP_ID,
                from_version=document.schema_version,
                to_version=target_version,
                document=document,
            )
        migrated = document.model_copy(update={"schema_version": target_version})
        return MigrationResult(
            outcome=MigrationOutcome.MIGRATED,
            from_app_id=APP_ID,
            to_app_id=APP_ID,
            from_version=document.schema_version,
            to_version=target_version,
            document=migrated,
        )

    def normalize(self, document: DocumentEnvelope) -> DocumentEnvelope:
        authored = dict(document.authored)
        normalized = {"mode": authored["mode"]}
        return document.model_copy(update={"normalized": normalized, "provider_revision": REVISION})

    def render(
        self,
        document: DocumentEnvelope,
        profile: RenderProfile,
        format: SourceFormat,
    ) -> RenderResult:
        data: Any = document.normalized if document.has_normalized else document.authored
        if format is SourceFormat.JSON:
            text = json.dumps(data, indent=2, sort_keys=True) + "\n"
        else:
            text = "\n".join(f"{key}: {value}" for key, value in data.items()) + "\n"
        return RenderResult(
            profile=profile,
            provider_revision=REVISION,
            format=format,
            text=text,
        )

    def invoke_operation(self, request: OperationRequest) -> OperationResult:
        return OperationResult(
            operation_id=request.operation_id,
            ok=True,
            output={"received": request.input},
        )

    def prepare_run(self, document: DocumentEnvelope) -> RunSpec:
        content = json.dumps(document.authored, sort_keys=True)
        mode = "wait" if document.authored.get("mode") == "cancel" else "complete"
        runner = Path(__file__).with_name("runner.py")
        return RunSpec(
            argv=(sys.executable, str(runner), mode),
            staging=(
                StagingEntry(action=StagingAction.WRITE, target="case.json", content=content),
            ),
            artifacts=(ArtifactDeclaration(name="result", path="result.json", optional=False),),
        )


def make_conformance_fixture() -> ProviderConformanceFixture:
    return ProviderConformanceFixture(
        content=b'{"mode":"demo"}',
        source=DocumentSource(format=SourceFormat.JSON, path="case.json"),
        operation_request=OperationRequest(
            operation_id=OPERATION_ID,
            app_id=APP_ID,
            input={"question": "ready"},
        ),
        target_version=V1,
    )
