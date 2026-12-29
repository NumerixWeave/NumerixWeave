"""Hostile and reference providers for the B1-4 service boundary tests."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from nw_mock_provider.implementation import MockProvider

from nw_capabilities.contracts import (
    Diagnostic,
    DiagnosticSource,
    DocumentEnvelope,
    EvaluationResult,
    MachineFacts,
    OperationRequest,
    OperationResult,
    OperationSafety,
    OperationSpec,
    OptionChoice,
    ParseResult,
    ProviderDescriptor,
    RecognitionCandidate,
    RecognitionConfidence,
    RunOptions,
    RunOptionsDescriptor,
    RunSpec,
    SchemaBundle,
    SemanticVersion,
    Severity,
    SupportState,
    UiStateRef,
)
from nw_capabilities.experimental import opt_in_error_message
from nw_capabilities.machine import machine_facts
from nw_capabilities.provider import DocumentRefusedError, ProviderRegistration
from nw_capabilities.run_launch import describe_run_options
from nw_capabilities.run_refusals import RUN_OPTIONS_SCOPE, RunRefusal, scoped_diagnostic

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


class _RunRefused(ValueError):
    def __init__(self, message: str, diagnostics: tuple[Diagnostic, ...]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


class _RefusingPrepareRunProvider(MockProvider):
    def prepare_run(self, document: DocumentEnvelope) -> RunSpec:
        del document
        raise _RunRefused(
            "the mesh file is missing",
            (
                Diagnostic(
                    code="mock.run.input_missing",
                    severity=Severity.ERROR,
                    message="Run input mesh.inp does not exist.",
                    source=DiagnosticSource.PROVIDER,
                    pointer="/mesh/file",
                ),
            ),
        )


def refusing_prepare_run_registration() -> ProviderRegistration:
    return _registration("refusing-prepare-run", _RefusingPrepareRunProvider)


class _RunOptionsProvider(MockProvider):
    """Takes options. The returned argv shows which ones, and which machine facts, arrived."""

    app_id = "run-options"

    def run_options(self) -> RunOptionsDescriptor:
        count = os.environ.get("NW_CAPABILITIES_RUN_OPTIONS_COUNT")
        if count is not None:
            with Path(count).open("a", encoding="utf-8") as stream:
                stream.write("asked\n")
        return RunOptionsDescriptor(
            app_id=self.app_id,
            supported=True,
            options_schema=RunOptions.model_json_schema(),
            backends=(OptionChoice(value="cpu"),),
            launchers=(
                OptionChoice(value="none", max_processes=1),
                OptionChoice(value="torchrun", max_processes=3),
            ),
            machine=MachineFacts(
                platform="linux",
                cpu_count=5,
                gpu_count=3,
                gpu_source="nvidia-smi",
                torch_installed=True,
            ),
        )

    def prepare_run(self, document: DocumentEnvelope, options: RunOptions | None = None) -> RunSpec:
        del document
        if options is None:
            return RunSpec(argv=(sys.executable, "-c", "print('no options')"))
        if options.backend == "metal":
            raise RunRefusal(
                "Metal exists on macOS only.",
                (
                    scoped_diagnostic(
                        RUN_OPTIONS_SCOPE,
                        "/backend",
                        "Metal exists on macOS only.",
                        code="run_option_unavailable",
                    ),
                ),
                code="run_option_unavailable",
            )
        seen = {
            "options": options.model_dump(mode="json"),
            "machine": machine_facts().model_dump(mode="json"),
        }
        return RunSpec(argv=(sys.executable, "-c", "print()", json.dumps(seen)))


def run_options_registration() -> ProviderRegistration:
    return _registration("run-options", _RunOptionsProvider)


class _MockRunOptionsProvider(_RunOptionsProvider):
    """Takes options and reads documents, under the name that the mock documents carry."""

    app_id = "mockapp"


def mock_run_options_registration() -> ProviderRegistration:
    return _registration("mockapp", _MockRunOptionsProvider)


class _MachineRunOptionsProvider(MockProvider):
    """Describes the machine from the facts it is given, as the apps do."""

    def run_options(self) -> RunOptionsDescriptor:
        return describe_run_options("machine-run-options", RunOptions, backends=("cpu", "cuda"))


def machine_run_options_registration() -> ProviderRegistration:
    return _registration("machine-run-options", _MachineRunOptionsProvider)


class _FailingRunOptionsProvider(MockProvider):
    def run_options(self) -> RunOptionsDescriptor:
        raise RuntimeError("the probe exploded")


def failing_run_options_registration() -> ProviderRegistration:
    return _registration("failing-run-options", _FailingRunOptionsProvider)


class _WrongRunOptionsProvider(_RunOptionsProvider):
    app_id = "somebody-else"


def wrong_run_options_registration() -> ProviderRegistration:
    return _registration("wrong-run-options", _WrongRunOptionsProvider)


class _HalfRunOptionsProvider(_RunOptionsProvider):
    app_id = "half-run-options"

    def prepare_run(self, document: DocumentEnvelope) -> RunSpec:
        return super().prepare_run(document)


def half_run_options_registration() -> ProviderRegistration:
    return _registration("half-run-options", _HalfRunOptionsProvider)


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


class _ProbedProvider(MockProvider):
    """Does what the content of a recognition request names."""

    def __init__(self) -> None:
        super().__init__()
        self._directory = Path.cwd()

    def recognize(self, content: bytes, source: Any = None) -> RecognitionCandidate:
        del source
        behaviour = content.decode()
        reason = behaviour
        if behaviour == "pid":
            reason = str(os.getpid())
        elif behaviour == "directory":
            reason = str(self._directory)
        elif behaviour == "sleep":
            time.sleep(1.5)
        elif behaviour.startswith("work "):
            # Long work with a child process, both deaf to a polite end. The file named in the
            # request gets the two process ids.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import signal, time\n"
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "print(flush=True)\n"
                    "time.sleep(120)",
                ],
                stdout=subprocess.PIPE,
            )
            assert child.stdout is not None
            child.stdout.readline()
            file = Path(behaviour.removeprefix("work "))
            file.with_suffix(".part").write_text(f"{os.getpid()} {child.pid}", encoding="utf-8")
            file.with_suffix(".part").rename(file)
            time.sleep(120)
        elif behaviour == "noise":
            print("python output")
            os.write(1, b"native output\n")
            reason = "noise survived"
        elif behaviour == "refuse":
            raise DocumentRefusedError(
                "not this one",
                (
                    Diagnostic(
                        code="mock.refused",
                        severity=Severity.ERROR,
                        message="mode is not supported",
                        source=DiagnosticSource.PROVIDER,
                        pointer="/mode",
                    ),
                ),
            )
        elif behaviour == "raise":
            raise RuntimeError("provider exploded")
        elif behaviour == "abort":
            os.write(2, b"native code gave up\n")
            os._exit(3)
        return RecognitionCandidate(
            app_id="probed",
            provider_id="probed-provider",
            score=0.5,
            confidence=RecognitionConfidence.LOW,
            reasons=(reason,),
        )


def probed_registration() -> ProviderRegistration:
    return _registration("probed", _ProbedProvider)


class _SlowImportProvider(MockProvider):
    def __init__(self) -> None:
        time.sleep(0.6)
        super().__init__()


def slow_import_registration() -> ProviderRegistration:
    return _registration("slow-import", _SlowImportProvider)


class _BrokenImportProvider(MockProvider):
    def __init__(self) -> None:
        raise ImportError("import exploded")


def broken_import_registration() -> ProviderRegistration:
    return _registration("broken-import", _BrokenImportProvider)


class _MoodyMetadataProvider(MockProvider):
    """Its ``manifest`` does what the text of the file in ``NW_CAPABILITIES_MOOD`` says."""

    def __init__(self) -> None:
        super().__init__()
        self._mood = Path(os.environ["NW_CAPABILITIES_MOOD"])
        with self._mood.with_name("processes.txt").open("a", encoding="utf-8") as stream:
            stream.write(f"{os.getpid()}\n")

    def manifest(self) -> Any:
        mood = self._mood.read_text(encoding="utf-8")
        if mood == "slow":
            time.sleep(0.6)
        elif mood == "broken":
            raise RuntimeError("manifest exploded")
        return super().manifest()


def moody_metadata_registration() -> ProviderRegistration:
    return _registration("mockapp", _MoodyMetadataProvider)


class _CheckedProvider(MockProvider):
    """Judges a document by what its ``mode`` names."""

    def __init__(self) -> None:
        super().__init__()
        self._directory = Path.cwd()

    def evaluate(self, document: DocumentEnvelope) -> EvaluationResult:
        mode = document.authored["mode"]
        if mode == "needs opt-in":
            return EvaluationResult(
                valid=False,
                document=document,
                diagnostics=(
                    _mock_diagnostic(opt_in_error_message(["mode='new'"]), Severity.ERROR, "/mode"),
                ),
            )
        if mode == "remarks":
            return EvaluationResult(
                valid=True,
                document=document,
                diagnostics=(
                    _mock_diagnostic("coarse grid", Severity.WARNING, "/mode"),
                    _mock_diagnostic("a name helps", Severity.HINT, ""),
                ),
            )
        states = tuple(
            UiStateRef(pointer=pointer, state=SupportState.UNSUPPORTED, reason="not available")
            for pointer in ("/unsupported", "/never-written")
        )
        return EvaluationResult(valid=True, document=document, ui_state=states)

    def normalize(self, document: DocumentEnvelope) -> DocumentEnvelope:
        files = document.authored.get("files", [])
        return document.model_copy(
            update={
                "normalized": document.authored,
                "provider_revision": "service-test-0.1.0",
                "resource_resolutions": tuple(
                    {
                        "pointer": f"/files/{index}",
                        "authored": name,
                        "resolved": str((self._directory / name).resolve()),
                        "exists": (self._directory / name).exists(),
                    }
                    for index, name in enumerate(files)
                ),
            }
        )

    def prepare_run(self, document: DocumentEnvelope) -> RunSpec:
        mode = document.authored["mode"]
        if mode == "exploding":
            raise ValueError("prepare_run exploded")
        if mode == "refused":
            raise DocumentRefusedError(
                "cannot run this", (_mock_diagnostic("no backend", Severity.ERROR, "/mode"),)
            )
        return super().prepare_run(document)


def _mock_diagnostic(message: str, severity: Severity, pointer: str) -> Diagnostic:
    return Diagnostic(
        code="mock.finding",
        severity=severity,
        message=message,
        source=DiagnosticSource.PROVIDER,
        pointer=pointer,
    )


def checked_registration() -> ProviderRegistration:
    return _registration("mockapp", _CheckedProvider)


class _MeshProvider(MockProvider):
    """Opens ``mesh.file`` in every call that gets a document, so nothing but the service can
    keep it from a file. It finds the file as the applications do."""

    def __init__(self) -> None:
        super().__init__()
        self._directory = Path.cwd()

    def _mesh(self, document: DocumentEnvelope) -> tuple[str, Path, list[Path]]:
        name = document.authored["mesh"]["file"]
        beside = (self._directory / document.source.path).resolve().parent
        places = [(start / name).resolve() for start in (beside, self._directory)]
        place = next((item for item in places if item.is_file()), places[0])
        if place.is_file():
            place.read_text(encoding="utf-8")
        return name, place, places

    def evaluate(self, document: DocumentEnvelope) -> EvaluationResult:
        self._mesh(document)
        return super().evaluate(document)

    def normalize(self, document: DocumentEnvelope) -> DocumentEnvelope:
        name, place, places = self._mesh(document)
        found = {
            "pointer": "/mesh/file",
            "authored": name,
            "resolved": str(place),
            "exists": place.is_file(),
            "candidates": [str(item) for item in places],
        }
        return document.model_copy(
            update={
                "normalized": document.authored,
                "provider_revision": "service-test-0.1.0",
                "resource_resolutions": (found,),
            }
        )

    def prepare_run(self, document: DocumentEnvelope) -> RunSpec:
        name, place, places = self._mesh(document)
        if not place.is_file():
            finding = _mock_diagnostic(f"{name} is missing", Severity.ERROR, "/mesh/file")
            details = {"candidates": [str(item) for item in places]}
            raise _RunRefused(
                "the mesh file is missing", (finding.model_copy(update={"details": details}),)
            )
        if document.authored["mode"] == "refused":
            finding = _mock_diagnostic("the mesh does not fit", Severity.ERROR, "/mesh/file")
            raise DocumentRefusedError("cannot run this", (finding,))
        return super().prepare_run(document)

    def invoke_operation(self, request: OperationRequest) -> OperationResult:
        # Like the applications, it reads nothing outside the directory in which it works.
        file = (self._directory / request.input["path"]).resolve()
        inside = file.is_relative_to(self._directory.resolve())
        text = file.read_text(encoding="utf-8") if inside and file.is_file() else ""
        return OperationResult(
            operation_id=request.operation_id, ok=True, output={"inside": inside, "text": text}
        )


def mesh_registration() -> ProviderRegistration:
    return _registration("mockapp", _MeshProvider)
