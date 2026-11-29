"""Reusable, client-neutral conformance checks for capability providers.

The module intentionally has no pytest dependency.  Application repositories
can parametrize their own tests over :func:`provider_conformance_cases`, call
:func:`assert_provider_conforms`, or inspect the structured report directly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .contracts import (
    AppManifest,
    AuthoringProfile,
    Catalog,
    DocumentEnvelope,
    DocumentSource,
    EvaluationResult,
    MigrationResult,
    OperationRequest,
    OperationResult,
    OperationSpec,
    ParseResult,
    RecognitionCandidate,
    RenderProfile,
    RenderResult,
    RunSpec,
    SchemaBundle,
    SemanticVersion,
    SourceFormat,
    Template,
    Workflow,
    check_authoring_references,
    check_profile_matches_manifest,
)
from .provider import SimulationCapabilityProvider


@dataclass(frozen=True)
class ProviderConformanceFixture:
    """One provider-owned, known-valid sample used across every contract area."""

    content: bytes
    source: DocumentSource
    operation_request: OperationRequest
    target_version: SemanticVersion
    widget_ids: frozenset[str] = frozenset()
    render_profile: RenderProfile = RenderProfile.CANONICAL
    render_format: SourceFormat = SourceFormat.JSON


@dataclass(frozen=True)
class ConformanceFailure:
    case: str
    message: str


@dataclass(frozen=True)
class ConformanceCaseResult:
    name: str
    failures: tuple[ConformanceFailure, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class ProviderConformanceReport:
    cases: tuple[ConformanceCaseResult, ...]

    @property
    def failures(self) -> tuple[ConformanceFailure, ...]:
        return tuple(failure for case in self.cases for failure in case.failures)

    @property
    def passed(self) -> bool:
        return not self.failures

    def raise_for_failures(self) -> None:
        if self.failures:
            raise ProviderConformanceError(self.failures)


class ProviderConformanceError(AssertionError):
    def __init__(self, failures: tuple[ConformanceFailure, ...]) -> None:
        self.failures = failures
        summary = "; ".join(f"{failure.case}: {failure.message}" for failure in failures)
        super().__init__(f"provider conformance failed: {summary}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _unique(values: tuple[str, ...], label: str) -> None:
    _require(len(set(values)) == len(values), f"{label} must be unique, got {values}")


def _protocol_case(
    provider: SimulationCapabilityProvider, fixture: ProviderConformanceFixture
) -> None:
    del fixture
    _require(
        isinstance(provider, SimulationCapabilityProvider),
        "provider does not implement SimulationCapabilityProvider",
    )


def _manifest_case(
    provider: SimulationCapabilityProvider, fixture: ProviderConformanceFixture
) -> None:
    del fixture
    manifest = provider.manifest()
    _require(isinstance(manifest, AppManifest), "manifest() must return AppManifest")
    _require(
        manifest.provider.provider_api_version == manifest.versions.provider,
        "manifest provider_api_version must equal versions.provider",
    )


def _schemas_case(
    provider: SimulationCapabilityProvider, fixture: ProviderConformanceFixture
) -> None:
    del fixture
    manifest = provider.manifest()
    schemas = provider.schemas()
    _require(bool(schemas), "schemas() must return at least one SchemaBundle")
    _require(
        all(isinstance(schema, SchemaBundle) for schema in schemas),
        "schemas() returned a non-SchemaBundle value",
    )
    _unique(tuple(schema.schema_id for schema in schemas), "schema ids")
    published = {(schema.schema_id, schema.version.as_tuple()) for schema in schemas}
    declared = {(ref.schema_id, ref.version.as_tuple()) for ref in manifest.document_schemas}
    _require(declared <= published, "every manifest schema reference must be published")


def _authoring_case(
    provider: SimulationCapabilityProvider, fixture: ProviderConformanceFixture
) -> None:
    manifest = provider.manifest()
    profile = provider.authoring_profile()
    catalogs = provider.catalogs()
    operations = provider.operations()
    _require(
        isinstance(profile, AuthoringProfile),
        "authoring_profile() must return AuthoringProfile",
    )
    profile_errors = check_profile_matches_manifest(profile, manifest)
    _require(not profile_errors, f"authoring profile disagrees with manifest: {profile_errors}")
    violations = check_authoring_references(
        profile,
        schema_ids=set(manifest.schema_ids),
        catalog_ids={catalog.id for catalog in catalogs},
        operation_ids={operation.id for operation in operations},
        widget_ids=set(fixture.widget_ids),
        capability_ids=set(manifest.capability_ids),
    )
    relevant = tuple(
        violation for violation in violations if violation.kind != "widget" or violation.fatal
    )
    _require(not relevant, f"authoring references do not resolve: {relevant}")


def _catalogs_case(
    provider: SimulationCapabilityProvider, fixture: ProviderConformanceFixture
) -> None:
    del fixture
    manifest = provider.manifest()
    catalogs = provider.catalogs()
    templates = provider.templates()
    workflows = provider.workflows()
    _require(
        all(isinstance(catalog, Catalog) for catalog in catalogs),
        "catalogs() returned a non-Catalog value",
    )
    _require(
        all(isinstance(template, Template) for template in templates),
        "templates() returned a non-Template value",
    )
    _require(
        all(isinstance(workflow, Workflow) for workflow in workflows),
        "workflows() returned a non-Workflow value",
    )
    _unique(tuple(catalog.id for catalog in catalogs), "catalog ids")
    _unique(tuple(template.id for template in templates), "template ids")
    _unique(tuple(workflow.id for workflow in workflows), "workflow ids")
    _require(
        all(template.applies_to.matches(manifest) for template in templates),
        "every template must apply to its provider manifest",
    )
    _require(
        all(template.runnable or template.diagnostics for template in templates),
        "every non-runnable template must explain why through shared diagnostics",
    )
    _require(
        all(
            not ({"validation_status", "runnable", "diagnostics"} & set(template.model_extra or {}))
            for template in templates
        ),
        "template validation, runnability, and diagnostics must use shared contract fields",
    )
    _require(
        all(workflow.applies_to.matches(manifest) for workflow in workflows),
        "every workflow must apply to its provider manifest",
    )


def _operations_case(
    provider: SimulationCapabilityProvider, fixture: ProviderConformanceFixture
) -> None:
    manifest = provider.manifest()
    operations = provider.operations()
    _require(
        all(isinstance(operation, OperationSpec) for operation in operations),
        "operations() returned a non-OperationSpec value",
    )
    _unique(tuple(operation.id for operation in operations), "operation ids")
    _require(
        fixture.operation_request.app_id == manifest.app_id,
        "conformance operation request must target the provider app",
    )
    _require(
        fixture.operation_request.operation_id in {operation.id for operation in operations},
        "conformance operation request targets an undeclared operation",
    )
    result = provider.invoke_operation(fixture.operation_request)
    _require(
        isinstance(result, OperationResult),
        "invoke_operation() must return OperationResult",
    )
    _require(
        result.operation_id == fixture.operation_request.operation_id,
        "operation result id must match the request",
    )


def _documents_case(
    provider: SimulationCapabilityProvider, fixture: ProviderConformanceFixture
) -> None:
    manifest = provider.manifest()
    candidate = provider.recognize(fixture.content, fixture.source)
    _require(
        isinstance(candidate, RecognitionCandidate),
        "recognize() must return RecognitionCandidate",
    )
    _require(candidate.app_id == manifest.app_id, "recognition candidate app id must match")
    _require(
        candidate.provider_id == manifest.provider.provider_id,
        "recognition candidate provider id must match",
    )

    parsed = provider.parse(fixture.content, fixture.source)
    _require(isinstance(parsed, ParseResult), "parse() must return ParseResult")
    _require(
        parsed.ok and parsed.document is not None, "conformance sample must parse successfully"
    )
    document = parsed.document
    _require(document.app_id == manifest.app_id, "parsed document app id must match")

    evaluated = provider.evaluate(document)
    _require(
        isinstance(evaluated, EvaluationResult),
        "evaluate() must return EvaluationResult",
    )
    _require(evaluated.valid, "conformance sample must evaluate as structurally valid")

    normalized = provider.normalize(document)
    _require(
        isinstance(normalized, DocumentEnvelope),
        "normalize() must return DocumentEnvelope",
    )
    _require(normalized.has_normalized, "normalize() must populate the normalized document")

    migrated = provider.migrate(document, fixture.target_version)
    _require(isinstance(migrated, MigrationResult), "migrate() must return MigrationResult")
    rendered = provider.render(normalized, fixture.render_profile, fixture.render_format)
    _require(isinstance(rendered, RenderResult), "render() must return RenderResult")
    _require(rendered.text != "", "render() must return document text")


def _run_case(provider: SimulationCapabilityProvider, fixture: ProviderConformanceFixture) -> None:
    parsed = provider.parse(fixture.content, fixture.source)
    _require(
        parsed.ok and parsed.document is not None, "conformance sample must parse successfully"
    )
    if not provider.manifest().supports("run.execute"):
        return
    spec = provider.prepare_run(parsed.document)
    _require(isinstance(spec, RunSpec), "prepare_run() must return RunSpec")


_CASES: tuple[
    tuple[
        str,
        Callable[[SimulationCapabilityProvider, ProviderConformanceFixture], None],
    ],
    ...,
] = (
    ("protocol", _protocol_case),
    ("manifest", _manifest_case),
    ("schemas", _schemas_case),
    ("authoring", _authoring_case),
    ("catalogs", _catalogs_case),
    ("operations", _operations_case),
    ("documents", _documents_case),
    ("run", _run_case),
)


def provider_conformance_cases(
    provider: SimulationCapabilityProvider,
    fixture: ProviderConformanceFixture,
) -> tuple[ConformanceCaseResult, ...]:
    """Run each independent check and retain every failure for one report."""
    results: list[ConformanceCaseResult] = []
    for name, check in _CASES:
        try:
            check(provider, fixture)
        except Exception as exception:
            failure = ConformanceFailure(
                case=name,
                message=f"{type(exception).__name__}: {exception}",
            )
            results.append(ConformanceCaseResult(name=name, failures=(failure,)))
        else:
            results.append(ConformanceCaseResult(name=name))
    return tuple(results)


def check_provider_conformance(
    provider: SimulationCapabilityProvider,
    fixture: ProviderConformanceFixture,
) -> ProviderConformanceReport:
    return ProviderConformanceReport(cases=provider_conformance_cases(provider, fixture))


def assert_provider_conforms(
    provider: SimulationCapabilityProvider,
    fixture: ProviderConformanceFixture,
) -> ProviderConformanceReport:
    report = check_provider_conformance(provider, fixture)
    report.raise_for_failures()
    return report


__all__ = [
    "ConformanceCaseResult",
    "ConformanceFailure",
    "ProviderConformanceError",
    "ProviderConformanceFixture",
    "ProviderConformanceReport",
    "assert_provider_conforms",
    "check_provider_conformance",
    "provider_conformance_cases",
]
