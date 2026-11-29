"""Hostile and reference providers for the B1-4 service boundary tests."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from nw_mock_provider.implementation import MockProvider

from nw_capabilities.contracts import (
    DocumentEnvelope,
    EvaluationResult,
    OperationRequest,
    OperationResult,
    OperationSafety,
    OperationSpec,
    ParseResult,
    ProviderDescriptor,
    RecognitionCandidate,
    RecognitionConfidence,
    RunSpec,
    SchemaBundle,
    SemanticVersion,
)
from nw_capabilities.provider import ProviderRegistration

V1 = SemanticVersion(major=1, minor=0, patch=0)


def _registration(app_id: str, provider_factory: Any) -> ProviderRegistration:
    return ProviderRegistration(
        app_id=app_id,
        descriptor=ProviderDescriptor(
            provider_id=f"{app_id}-provider",
            distribution="nw-service-test-provider",
            distribution_version="0.1.0",
            provider_api_version=V1,
            revision="service-test-0.1.0",
        ),
        provider_factory=provider_factory,
    )


def mock_registration() -> ProviderRegistration:
    return _registration("mockapp", MockProvider)


class _ClaimingProvider(MockProvider):
    app_id = ""
    score = 0.0

    def recognize(self, content: bytes, source: Any = None) -> RecognitionCandidate:
        del content, source
        return RecognitionCandidate(
            app_id=self.app_id,
            provider_id=f"{self.app_id}-provider",
            score=self.score,
            confidence=RecognitionConfidence.HIGH,
            reasons=(f"{self.app_id} fixture",),
        )


class _FirstProvider(_ClaimingProvider):
    app_id = "first"
    score = 0.90


class _SecondProvider(_ClaimingProvider):
    app_id = "second"
    score = 0.82


def first_registration() -> ProviderRegistration:
    return _registration("first", _FirstProvider)


def second_registration() -> ProviderRegistration:
    return _registration("second", _SecondProvider)


class _InvalidRecognitionProvider(MockProvider):
    def recognize(self, content: bytes, source: Any = None) -> RecognitionCandidate:
        del content, source
        return RecognitionCandidate.model_construct(
            app_id="invalid-recognition",
            provider_id="invalid-recognition-provider",
            score=4.0,
            confidence="impossible",
            reasons=(),
        )


def invalid_recognition_registration() -> ProviderRegistration:
    return _registration("invalid-recognition", _InvalidRecognitionProvider)


class _InvalidParseProvider(MockProvider):
    def parse(self, content: bytes, source: Any) -> ParseResult:
        del content, source
        return {"ok": True}  # type: ignore[return-value]


def invalid_parse_registration() -> ProviderRegistration:
    return _registration("invalid-parse", _InvalidParseProvider)


class _RewritingEvaluateProvider(MockProvider):
    def evaluate(self, document: Any) -> EvaluationResult:
        rewritten = document.model_copy(update={"authored": {"mode": "rewritten"}})
        return EvaluationResult(valid=True, document=rewritten)


def rewriting_evaluate_registration() -> ProviderRegistration:
    return _registration("rewriting", _RewritingEvaluateProvider)


class _InvalidSchemaProvider(MockProvider):
    def schemas(self) -> tuple[SchemaBundle, ...]:
        valid = super().schemas()[0]
        invalid = SchemaBundle.model_construct(
            schema_id=valid.schema_id,
            version=valid.version,
            root={"type": "not-a-json-schema-type"},
            dialect=valid.dialect,
            revision=valid.revision,
        )
        return (invalid,)


def invalid_schema_registration() -> ProviderRegistration:
    return _registration("invalid-schema", _InvalidSchemaProvider)


class _SlowProvider(MockProvider):
    def recognize(self, content: bytes, source: Any = None) -> RecognitionCandidate:
        time.sleep(0.25)
        candidate = super().recognize(content, source)
        return candidate.model_copy(update={"app_id": "slow", "provider_id": "slow-provider"})


def slow_registration() -> ProviderRegistration:
    return _registration("slow", _SlowProvider)


class _DelayedSideEffectProvider(MockProvider):
    def recognize(self, content: bytes, source: Any = None) -> RecognitionCandidate:
        time.sleep(0.15)
        Path(os.environ["NW_CAPABILITIES_RUNTIME_SIDE_EFFECT"]).write_text(
            "provider survived timeout",
            encoding="utf-8",
        )
        candidate = super().recognize(content, source)
        return candidate.model_copy(
            update={
                "app_id": "delayed-side-effect",
                "provider_id": "delayed-side-effect-provider",
            }
        )


def delayed_side_effect_registration() -> ProviderRegistration:
    return _registration("delayed-side-effect", _DelayedSideEffectProvider)


class _CrashingRuntimeProvider(MockProvider):
    def recognize(self, content: bytes, source: Any = None) -> RecognitionCandidate:
        del content, source
        raise ValueError("runtime exploded")


def crashing_runtime_registration() -> ProviderRegistration:
    return _registration("crashing-runtime", _CrashingRuntimeProvider)


class _InvalidPrepareRunProvider(MockProvider):
    def prepare_run(self, document: DocumentEnvelope) -> RunSpec:
        del document
        return RunSpec.model_construct(argv=())


def invalid_prepare_run_registration() -> ProviderRegistration:
    return _registration("invalid-prepare-run", _InvalidPrepareRunProvider)


class _CrashingPrepareRunProvider(MockProvider):
    def prepare_run(self, document: DocumentEnvelope) -> RunSpec:
        del document
        raise ValueError("prepare_run exploded")


def crashing_prepare_run_registration() -> ProviderRegistration:
    return _registration("crashing-prepare-run", _CrashingPrepareRunProvider)


class _SlowPrepareRunProvider(MockProvider):
    def prepare_run(self, document: DocumentEnvelope) -> RunSpec:
        time.sleep(0.25)
        return super().prepare_run(document)


def slow_prepare_run_registration() -> ProviderRegistration:
    return _registration("slow-prepare-run", _SlowPrepareRunProvider)


class _DelayedPrepareRunSideEffectProvider(MockProvider):
    def prepare_run(self, document: DocumentEnvelope) -> RunSpec:
        time.sleep(0.15)
        Path(os.environ["NW_CAPABILITIES_PREPARE_RUN_SIDE_EFFECT"]).write_text(
            "provider survived timeout",
            encoding="utf-8",
        )
        return super().prepare_run(document)


def delayed_prepare_run_side_effect_registration() -> ProviderRegistration:
    return _registration(
        "delayed-prepare-run-side-effect",
        _DelayedPrepareRunSideEffectProvider,
    )


class _LongRunProvider(MockProvider):
    def prepare_run(self, document: DocumentEnvelope) -> RunSpec:
        del document
        return RunSpec(argv=(sys.executable, "-c", "import time; time.sleep(30)"))


def long_run_registration() -> ProviderRegistration:
    return _registration("long-run", _LongRunProvider)


class _MutatingOperationProvider(MockProvider):
    def operations(self) -> tuple[OperationSpec, ...]:
        return (
            OperationSpec(
                id="workspace.generate",
                title="Generate files",
                safety=OperationSafety.MUTATES_WORKSPACE,
            ),
        )


def mutating_operation_registration() -> ProviderRegistration:
    return _registration("mutating", _MutatingOperationProvider)


class _StreamingOperationProvider(MockProvider):
    def operations(self) -> tuple[OperationSpec, ...]:
        return (
            OperationSpec(
                id="document.stream",
                title="Stream inspection",
                streaming=True,
            ),
        )


def streaming_operation_registration() -> ProviderRegistration:
    return _registration("streaming", _StreamingOperationProvider)


class _MismatchedOperationProvider(MockProvider):
    def invoke_operation(self, request: OperationRequest) -> OperationResult:
        return OperationResult(operation_id="document.other", ok=True, output=request.input)


def mismatched_operation_registration() -> ProviderRegistration:
    return _registration("mismatched", _MismatchedOperationProvider)


class _InvalidSchemaOutputProvider(MockProvider):
    def operations(self) -> tuple[OperationSpec, ...]:
        schema = self.schemas()[0]
        return (
            OperationSpec(
                id="document.inspect",
                title="Inspect document",
                output_schema=schema.ref,
            ),
        )


def invalid_schema_output_registration() -> ProviderRegistration:
    return _registration("invalid-schema-output", _InvalidSchemaOutputProvider)


class _BudgetedOperationProvider(MockProvider):
    def operations(self) -> tuple[OperationSpec, ...]:
        return (
            OperationSpec(
                id="document.inspect",
                title="Inspect document with an explicit budget",
                timeout_seconds=180.0,
            ),
        )


def budgeted_operation_registration() -> ProviderRegistration:
    return _registration("budgeted", _BudgetedOperationProvider)
